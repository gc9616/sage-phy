"""Build index.html — a self-contained GitHub Pages findings site (served from repo root). All
assets embedded as base64 (Pages does not serve Git LFS). Mirrors docs/findings_summary.md and
merges the demo-site exhibits. Numbers read from results/report_data/ JSONs.

    .venv-rl/Scripts/python scripts/build_site.py
"""
import base64, io, json, csv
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


def gif(p, width=360, stride=2, max_frames=80):
    fr = imageio.mimread(p, memtest=False)
    out = []
    for f in fr[::stride][:max_frames]:
        im = Image.fromarray(f)
        if im.mode == "P":
            im = im.convert("RGB")
        w, h = im.size
        out.append(im.resize((width, int(h * width / w)), Image.LANCZOS))
    buf = io.BytesIO()
    out[0].save(buf, format="GIF", save_all=True, append_images=out[1:], loop=0, duration=90, optimize=True)
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()


au = json.loads((RD / "audit_summary.json").read_text())
ab = json.loads((RD / "ablation.json").read_text())
sl = json.loads((RD / "slotscene_summary.json").read_text())
mn = json.loads((RD / "manipulation_summary.json").read_text())
ins = json.loads((RD / "isaac_instability_summary.json").read_text())
pl = json.loads((RD / "plausibility_summary.json").read_text())
pm = json.loads((RD / "physics_micro_summary.json").read_text())
within, ntot = pl["summary"]["within"], pl["summary"]["n"]
shp, unc = round(ab["shipped"][1], 2), round(ab["-ang_cap"][1], 1)
fl, cl = ins["flagged"], ins["clean"]
rot_g = pm["rotation_achieved_deg_mean"]["grounded"]
rot_s = pm["rotation_achieved_deg_mean"]["sage"]

print("embedding assets…", flush=True)
IMG = {
    "scene": png(FIG / "isaac_realscene_establishing.png"),
    "falls": png(FIG / "isaac_placement_falls_sidebyside.png"),
    "train": png(RD / "stack_training_curves.png"),
    "slot_g": png(REB / "inscene_slot_grounded_strip.png"),
    "slot_s": png(REB / "inscene_slot_sage_strip.png"),
    "topple_g": png(WEB / "topple_grounded_strip.png"),
    "topple_s": png(WEB / "topple_sage_strip.png"),
    "g_slot_g": gif(REB / "inscene_slot_grounded.gif", 340),
    "g_slot_s": gif(REB / "inscene_slot_sage.gif", 340),
    "g_stack_roll": gif(WEB / "finetune_real_stack_grounded_demo.gif", 340),
    "g_settle": gif(FIG / "isaac_realscene_settle.gif", 440),
    "g_stack": gif(WEB / "stack_demo.gif", 340),
    "g_arm": gif(WEB / "arm_scene.gif", 340),
    "g_flip": gif(WEB / "arm_flip.gif", 340),
}

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grounding SAGE's Physics — Findings</title>
<style>
 :root{{--ink:#15181d;--mut:#5b6472;--bg:#fff;--card:#f6f7f9;--line:#e3e6ea;--accent:#0072B2;--bad:#D55E00;--good:#1b7f3b}}
 @media(prefers-color-scheme:dark){{:root{{--ink:#e8ebf0;--mut:#9aa3b2;--bg:#0f1216;--card:#171b21;--line:#272c34;--accent:#4aa3e0;--bad:#ff8a4c;--good:#58c07a}}}}
 *{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.62}}
 .wrap{{max-width:1000px;margin:0 auto;padding:0 20px}}
 header{{padding:56px 0 30px;border-bottom:1px solid var(--line)}}
 h1{{font-size:31px;margin:0 0 8px}} h2{{font-size:22px;margin:46px 0 8px;padding-top:8px}} h3{{font-size:15px;color:var(--mut);margin:0 0 18px;font-weight:500}}
 .lede{{font-size:17px;color:var(--mut);max-width:780px}}
 .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:26px 0}}
 .stat{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}}
 .stat b{{font-size:25px;display:block;line-height:1.1}} .stat span{{font-size:12px;color:var(--mut)}}
 table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}} th,td{{border:1px solid var(--line);padding:8px 10px;text-align:center}} th{{background:var(--card)}}
 td.g,b.g{{color:var(--good)}} td.b,b.b{{color:var(--bad)}} td.g,td.b{{font-weight:600}}
 img{{max-width:100%;border-radius:8px;border:1px solid var(--line);display:block;margin:8px 0}}
 .row{{display:flex;gap:16px;flex-wrap:wrap}} .col{{flex:1;min-width:300px}}
 .cap{{font-size:13px;color:var(--mut);margin:4px 0 0}}
 a{{color:var(--accent)}} .tag{{font-weight:700}} .tag.g{{color:var(--good)}} .tag.b{{color:var(--bad)}}
 .note{{background:var(--card);border-left:3px solid var(--accent);padding:10px 14px;border-radius:0 8px 8px 0;font-size:14px;margin:16px 0}}
 footer{{margin:50px 0;padding-top:20px;border-top:1px solid var(--line);color:var(--mut);font-size:13px}}
 p{{max-width:820px}}
</style></head><body>
<header><div class="wrap">
 <h1>Grounding SAGE's Physics</h1>
 <h3>Auditing the physical parameters of agentic 3D scene generation &middot; CS 6672</h3>
 <p class="lede">SAGE generates indoor scenes and certifies them with a <b>static-stability critic run under its own non-physical physics</b> — friction 10²⁰, damping 10, and a <b>0.5&nbsp;°/s angular-velocity cap</b>. Static stability is the wrong bar for embodied AI: the same frozen physics makes whole manipulation categories <i>physically impossible</i>, and certifies placements that fall apart under realistic physics.</p>
 <div class="stats">
  <div class="stat"><b>{shp}° <span style="font-size:13px">vs</span> {unc}°</b><span>rotation in 0.5&nbsp;s: SAGE cap vs uncapped (Isaac)</span></div>
  <div class="stat"><b class="g">{sl['slotscene_grounded_bc']['success_rate']}</b> <b class="b" style="display:inline">{sl['slotscene_sage_bc']['success_rate']}</b><span>learned slotting (rotation): grounded vs SAGE</span></div>
  <div class="stat"><b class="g">{mn['stack_grounded_bc']['success_rate']}</b> = <b class="g" style="display:inline">{mn['stack_sage_bc']['success_rate']}</b><span>learned stacking (translation): survives SAGE</span></div>
  <div class="stat"><b>{within}/{ntot}</b><span>SAGE masses plausible — mass is <i>not</i> the problem</span></div>
 </div>
</div></header>
<div class="wrap">

<h2>1 &middot; The mechanism — a 0.5&nbsp;°/s angular-velocity cap</h2>
<p>SAGE's loader caps every object's angular velocity at 0.5&nbsp;°/s. In Isaac Sim, commanding a fast spin yields only <b>{shp}° in 0.5&nbsp;s</b> under shipped physics; remove <i>only</i> that cap and the same command gives <b>{unc}°</b> (removing damping or the linear cap alone changes nothing). A 90° reorientation would take ~3&nbsp;minutes. Objects physically cannot tip, reorient, roll, or settle into a grasp — so the setting that makes scenes "stable" is exactly what makes them un-manipulable.</p>
<div class="row">
 <div class="col"><img src="{IMG['topple_g']}" alt="grounded topple"><p class="cap"><span class="tag g">grounded</span> an identical shove topples a tall object.</p></div>
 <div class="col"><img src="{IMG['topple_s']}" alt="sage no topple"><p class="cap"><span class="tag b">SAGE</span> the same shove — it cannot rotate (0.0° at every magnitude).</p></div>
</div>
<img src="{IMG['g_stack']}" alt="stacking disturbance" style="max-width:360px"><p class="cap">Why "stable" is misleading: a pre-built tower takes an identical nudge — under SAGE's cap it can't topple (certified stable); grounded, it falls.</p>

<h2>2 &middot; The scenes carry authored defects</h2>
<p>A pure-geometry audit over all {au['n_scenes']} local scenes ({au['total_manipulands']:,} manipulands): <b>{au['pct_overlapping']}%</b> of objects overlap a neighbour and <b>{au['pct_embedded']}%</b> are embedded in their support. These pass SAGE's critic only because its pinned physics freezes them — remove the pinning (below) and they move.</p>
<div class="row">
 <div class="col"><img src="{IMG['scene']}" alt="real SAGE scene"><p class="cap">A real SAGE scene in its native Isaac backend (real meshes).</p></div>
 <div class="col"><img src="{IMG['falls']}" alt="placement falls"><p class="cap">Left: a SAGE-certified placement. Right: it falls under realistic physics.</p></div>
</div>

<h2>3 &middot; The consequence — translation survives, rotation does not</h2>
<p>Behaviour cloning from a scripted expert, in a real reconstructed SAGE scene (arm on the table, decluttered working surface). Identical arm, pipeline, and training budget for both columns — <b>only the physics backend differs.</b></p>
<table>
 <tr><th>in-scene task</th><th>grounded physics</th><th>SAGE physics</th></tr>
 <tr><td><b>Stacking</b> — translation</td><td class="g">{mn['stack_grounded_bc']['success_rate']}</td><td class="g">{mn['stack_sage_bc']['success_rate']}</td></tr>
 <tr><td><b>Slotting</b> — needs ~90° rotation</td><td class="g">{sl['slotscene_grounded_bc']['success_rate']}</td><td class="b">{sl['slotscene_sage_bc']['success_rate']}</td></tr>
</table>
<p>With the expert commanding the same ~90° turn, the book actually rotates <b>{rot_g}° (grounded)</b> vs <b>{rot_s}° (SAGE)</b> — a ~40× collapse.</p>
<p style="margin-top:18px"><b>Policy rollouts (full rendered forward passes).</b> The learned policy executing one episode, rendered in the reconstructed scene:</p>
<div class="row">
 <div class="col"><img src="{IMG['g_stack_roll']}" alt="stacking rollout"><p class="cap"><span class="tag g">stacking ✓</span> translation — the policy stacks successfully under SAGE <i>and</i> grounded.</p></div>
 <div class="col"><img src="{IMG['g_slot_g']}" alt="grounded slotting rollout"><p class="cap"><span class="tag g">slotting, grounded ✓</span> the book rotates and slots in.</p></div>
 <div class="col"><img src="{IMG['g_slot_s']}" alt="sage slotting rollout"><p class="cap"><span class="tag b">slotting, SAGE ✗</span> the cap throttles the turn — it arrives crosswise and can't seat.</p></div>
</div>
<img src="{IMG['slot_g']}" alt="grounded filmstrip"><p class="cap">Grounded slotting, in-scene: pick → rotate → slot (filmstrip of the rollout above).</p>
<img src="{IMG['slot_s']}" alt="sage filmstrip"><p class="cap">SAGE slotting, same commands: no rotation — fails to seat.</p>

<h2>4 &middot; The flaw is training-method specific</h2>
<p>On the pure-translation <b>stacking</b> task, SAGE's <i>linear</i> cap + damping starve the <b>RL reward signal</b> (left) — the policy barely gets a gradient — while <b>behaviour cloning</b> (right), which clones demonstrations, converges under both. Rotation fails for <i>both</i> methods; BC too, because the expert itself can't produce a successful demo to clone.</p>
<img src="{IMG['train']}" alt="training curves">
<p class="cap">PPO reward never recovers under SAGE (single-run curriculum); BC imitation loss converges under both. Translation is learnable by BC under SAGE; rotation is learnable by no method.</p>

<h2>5 &middot; Interpenetration → instability (Isaac, real meshes, {ins['n_scenes']} scenes)</h2>
<p>Settled {fl['n']+cl['n']:,} objects under realistic physics (SAGE's pinning removed). Interpenetrating ("flagged") objects destabilize <b>2.4–2.9×</b> more than clean ones — and the cheap metadata flag predicts it. The typical object is stable: this is a meaningful unstable minority, not a wholesale explosion.</p>
<table>
 <tr><th></th><th>flagged (interpenetrating)</th><th>clean</th></tr>
 <tr><td>median drift</td><td class="b">{fl['median_drift_cm']} cm</td><td>{cl['median_drift_cm']} cm</td></tr>
 <tr><td>frac tilting &gt;20°</td><td class="b">{round(fl['frac_tilt_over_20deg']*100)}%</td><td>{round(cl['frac_tilt_over_20deg']*100)}%</td></tr>
 <tr><td>frac drifting &gt;1 cm</td><td class="b">{round(fl['frac_drift_over_1cm']*100)}%</td><td>{round(cl['frac_drift_over_1cm']*100)}%</td></tr>
</table>
<img src="{IMG['g_settle']}" alt="scene settling" style="max-width:480px"><p class="cap">A SAGE scene settling once the pinning is removed — objects held only by the frozen physics shift and fall.</p>

<h2>6 &middot; Usability: the arm does work in grounded scenes</h2>
<p>The pipeline is real: a Franka grasps and manipulates actual SAGE objects once the scene is grounded. The same scripted motion under SAGE leaves tall objects upright (nothing to learn from) — the training blocker, visceral.</p>
<div class="row">
 <div class="col"><img src="{IMG['g_arm']}" alt="arm grasp"><p class="cap">Grasping a real SAGE object on the reconstructed table.</p></div>
 <div class="col"><img src="{IMG['g_flip']}" alt="arm flip blocker"><p class="cap">Same scripted push: grounded topples the object; SAGE won't rotate it — so no successful demonstration can even be collected.</p></div>
</div>

<h2>7 &middot; What's <i>not</i> the problem: mass &amp; friction</h2>
<p>The audit came back <i>against</i> the proposal's own hypotheses: SAGE's VLM masses are within the plausible range for <b>{within}/{ntot}</b> objects, and friction is moot for sliding (damping dominates). So the fix isn't grounding parameters — it's the <b>certification step</b>: certify under realistic physics and require manipulable targets. A design for that manipulation-readiness critic ships in the repo.</p>

<div class="note"><b>Honesty notes.</b> Success rates are under our arm/BC pipeline — the <i>contrast</i> is the robust claim, not the exact numbers. The RL curves are single-run. The angular cap is Isaac-validated; the simplified MuJoCo stepper's contact-separation behaviour is <i>not</i> faithful and is excluded. Isaac ran on a CPU fallback; the clean-vs-flagged contrast held steady from 8 → {ins['n_scenes']} scenes.</div>

<footer>
 Full numbers, methods &amp; per-figure data: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/findings_summary.md">findings_summary.md</a> &middot;
 history: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/project_history.md">project_history.md</a> &middot;
 improved critic: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/improved_harness.md">improved_harness.md</a> &middot;
 code &amp; data: <a href="https://github.com/gc9616/sage-phy">github.com/gc9616/sage-phy</a>
</footer>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
