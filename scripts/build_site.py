"""Build docs/index.html — a self-contained GitHub Pages findings site. All assets are embedded as
base64 (GitHub Pages does NOT serve Git LFS files, so nothing can be referenced externally). Big
GIFs are downscaled to web size first to keep the page light. Numbers are read from the data JSONs so
the page always matches results/report_data/.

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
OUT = ROOT / "docs" / "index.html"


def b64_png(p):
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def b64_gif(p, width=380, stride=1, max_frames=90):
    """Downscale a GIF to `width` px and re-encode, to shrink the embedded payload."""
    frames = imageio.mimread(p, memtest=False)
    out = []
    for i, fr in enumerate(frames[::stride][:max_frames]):
        im = Image.fromarray(fr)
        if im.mode == "P":
            im = im.convert("RGB")
        w, h = im.size
        im = im.resize((width, int(h * width / w)), Image.LANCZOS)
        out.append(im)
    buf = io.BytesIO()
    out[0].save(buf, format="GIF", save_all=True, append_images=out[1:], loop=0,
                duration=90, optimize=True)
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()


# ---- numbers from data ----
audit = json.loads((RD / "audit_summary.json").read_text())
abl = json.loads((RD / "ablation.json").read_text())
slot = json.loads((RD / "slotscene_summary.json").read_text())
manip = json.loads((RD / "manipulation_summary.json").read_text())
inst = json.loads((RD / "isaac_instability_summary.json").read_text())
plaus = json.loads((RD / "plausibility_summary.json").read_text())
within = plaus["summary"]["within"]; ntot = plaus["summary"]["n"]

shipped_deg = round(abl["shipped"][1], 2)
uncapped_deg = round(abl["-ang_cap"][1], 1)
fl, cl = inst["flagged"], inst["clean"]

print("embedding assets (downscaling gifs)…", flush=True)
A = {
    "train": b64_png(RD / "stack_training_curves.png"),
    "slot_g": b64_png(REB / "seed9000_strip.png"),
    "slot_s": b64_png(REB / "seed9000_sage_strip.png"),
    "isaac_scene": b64_png(FIG / "isaac_realscene_establishing.png"),
    "isaac_falls": b64_png(FIG / "isaac_placement_falls_sidebyside.png"),
    "gif_slot_g": b64_gif(REB / "seed9000.gif", width=320, stride=2),
    "gif_slot_s": b64_gif(REB / "seed9000_sage.gif", width=320, stride=2),
    "gif_settle": b64_gif(FIG / "isaac_realscene_settle.gif", width=440, stride=2),
}

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grounding SAGE's Physics — Findings</title>
<style>
 :root{{--ink:#15181d;--mut:#5b6472;--bg:#ffffff;--card:#f6f7f9;--line:#e3e6ea;--accent:#0072B2;--bad:#D55E00;--good:#1b7f3b}}
 @media(prefers-color-scheme:dark){{:root{{--ink:#e8ebf0;--mut:#9aa3b2;--bg:#0f1216;--card:#171b21;--line:#272c34;--accent:#4aa3e0;--bad:#ff8a4c;--good:#58c07a}}}}
 *{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}}
 .wrap{{max-width:980px;margin:0 auto;padding:0 20px}}
 header{{padding:56px 0 28px;border-bottom:1px solid var(--line)}}
 h1{{font-size:30px;margin:0 0 8px}} h2{{font-size:21px;margin:40px 0 10px}} h3{{font-size:15px;color:var(--mut);margin:0 0 20px;font-weight:500}}
 .lede{{font-size:17px;color:var(--mut);max-width:760px}}
 .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:26px 0}}
 .stat{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}}
 .stat b{{font-size:26px;display:block}} .stat span{{font-size:12px;color:var(--mut)}}
 table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}} th,td{{border:1px solid var(--line);padding:8px 10px;text-align:center}} th{{background:var(--card)}}
 td.g{{color:var(--good);font-weight:600}} td.b{{color:var(--bad);font-weight:600}}
 img{{max-width:100%;border-radius:8px;border:1px solid var(--line);display:block;margin:8px 0}}
 .row{{display:flex;gap:16px;flex-wrap:wrap}} .col{{flex:1;min-width:300px}}
 .cap{{font-size:13px;color:var(--mut);margin:4px 0 0}}
 a{{color:var(--accent)}} .tag{{font-weight:700}} .tag.g{{color:var(--good)}} .tag.b{{color:var(--bad)}}
 code{{background:var(--card);padding:1px 5px;border-radius:4px;font-size:13px}}
 footer{{margin:48px 0;padding-top:20px;border-top:1px solid var(--line);color:var(--mut);font-size:13px}}
 .note{{background:var(--card);border-left:3px solid var(--accent);padding:10px 14px;border-radius:0 8px 8px 0;font-size:14px;margin:14px 0}}
</style></head><body>
<header><div class="wrap">
 <h1>Grounding SAGE's Physics</h1>
 <h3>Auditing the physical parameters of agentic 3D scene generation &middot; CS 6672</h3>
 <p class="lede">SAGE generates indoor scenes and certifies them with a <b>static-stability critic run under its own non-physical physics</b> (friction 10²⁰, damping 10, a <b>0.5&nbsp;°/s angular-velocity cap</b>). Static stability is the wrong bar for embodied AI: the same frozen physics certifies scenes a robot cannot manipulate, and makes whole task categories physically impossible.</p>
 <div class="stats">
  <div class="stat"><b>{audit['pct_usable_targets']}%</b><span>objects usable as manipulation targets ({audit['total_manipulands']:,} across {audit['n_scenes']} scenes)</span></div>
  <div class="stat"><b>{shipped_deg}°</b><span>rotation in 0.5&nbsp;s under SAGE vs <b>{uncapped_deg}°</b> uncapped</span></div>
  <div class="stat"><b>{slot['slotscene_grounded_bc']['success_rate']} → {slot['slotscene_sage_bc']['success_rate']}</b><span>learned slotting: grounded vs SAGE physics</span></div>
  <div class="stat"><b>{within}/{ntot}</b><span>SAGE masses within plausible range (mass is <i>not</i> the problem)</span></div>
 </div>
</div></header>
<div class="wrap">

<h2>1 &middot; The mechanism: a 0.5&nbsp;°/s angular-velocity cap</h2>
<p>SAGE's loader caps every object's angular velocity at 0.5&nbsp;°/s. In Isaac Sim, commanding a fast spin produces only <b>{shipped_deg}° in 0.5&nbsp;s</b>; remove <i>only</i> that cap and the same command gives <b>{uncapped_deg}°</b> (removing damping or the linear cap alone does nothing). A 90° reorientation would take ~3&nbsp;minutes. Objects physically cannot tip, reorient, roll, or settle into a grasp.</p>

<h2>2 &middot; The scenes aren't manipulation-ready</h2>
<p>A geometry audit over all {audit['n_scenes']} local scenes: <b>{audit['pct_overlapping']}%</b> of objects overlap a neighbour, <b>{audit['pct_embedded']}%</b> are embedded in their support, and only <b>{audit['pct_usable_targets']}%</b> are usable targets — <b>{audit['scenes_with_zero_usable']}/{audit['n_scenes']}</b> scenes have none.</p>
<div class="row">
 <div class="col"><img src="{A['isaac_scene']}" alt="real SAGE scene in Isaac"><p class="cap">A real SAGE scene loaded in its native Isaac backend (real meshes).</p></div>
 <div class="col"><img src="{A['isaac_falls']}" alt="placement falls under real physics"><p class="cap">Left: a SAGE-certified placement. Right: it falls once realistic physics is applied.</p></div>
</div>

<h2>3 &middot; The consequence: translation survives, rotation does not</h2>
<p>Behaviour-cloned manipulation in a real reconstructed scene (identical arm, pipeline, and budget — only the physics backend differs):</p>
<table>
 <tr><th>in-scene task</th><th>grounded physics</th><th>SAGE physics</th></tr>
 <tr><td><b>Stacking</b> (translation)</td><td class="g">{manip['stack_grounded_bc']['success_rate']}</td><td class="g">{manip['stack_sage_bc']['success_rate']}</td></tr>
 <tr><td><b>Slotting</b> (needs ~90° rotation)</td><td class="g">{slot['slotscene_grounded_bc']['success_rate']}</td><td class="b">{slot['slotscene_sage_bc']['success_rate']}</td></tr>
</table>
<div class="row">
 <div class="col"><img src="{A['gif_slot_g']}" alt="grounded slotting success"><p class="cap"><span class="tag g">grounded ✓</span> the book rotates and slots in.</p></div>
 <div class="col"><img src="{A['gif_slot_s']}" alt="sage slotting failure"><p class="cap"><span class="tag b">SAGE ✗</span> the cap throttles the turn — it arrives crosswise and topples.</p></div>
</div>
<img src="{A['slot_g']}" alt="grounded filmstrip"><p class="cap">Grounded: pick → rotate → slot (filmstrip).</p>
<img src="{A['slot_s']}" alt="sage filmstrip"><p class="cap">SAGE: same commands, no rotation — fails to seat.</p>

<h2>4 &middot; The flaw is training-method specific</h2>
<p>On the pure-translation <b>stacking</b> task, SAGE's <i>linear</i> cap + damping starve the <b>RL reward signal</b> (left) — the policy barely gets a gradient — while <b>behaviour cloning</b> (right), which clones demonstrations, converges under both. Rotation fails for <i>both</i> methods, BC too, because the expert itself can't produce a successful demo to clone.</p>
<img src="{A['train']}" alt="training curves">
<p class="cap">PPO reward never recovers under SAGE (single-run curriculum logs); BC imitation loss converges under both. Translation is learnable by BC under SAGE; rotation is not learnable by any method.</p>

<h2>5 &middot; Interpenetration → instability (Isaac, real meshes, {inst['n_scenes']} scenes)</h2>
<p>Settled {fl['n']+cl['n']:,} objects under realistic physics (SAGE's pinning removed). Interpenetrating ("flagged") objects destabilize <b>2.4–2.9×</b> more than clean ones; the cheap metadata flag predicts it. The typical object is stable — this is a meaningful unstable minority, not a wholesale explosion.</p>
<table>
 <tr><th></th><th>flagged (interpenetrating)</th><th>clean</th></tr>
 <tr><td>median drift</td><td class="b">{fl['median_drift_cm']} cm</td><td>{cl['median_drift_cm']} cm</td></tr>
 <tr><td>frac tilting &gt;20°</td><td class="b">{round(fl['frac_tilt_over_20deg']*100)}%</td><td>{round(cl['frac_tilt_over_20deg']*100)}%</td></tr>
 <tr><td>frac drifting &gt;1 cm</td><td class="b">{round(fl['frac_drift_over_1cm']*100)}%</td><td>{round(cl['frac_drift_over_1cm']*100)}%</td></tr>
</table>
<img src="{A['gif_settle']}" alt="scene settling under real physics" style="max-width:480px"><p class="cap">A SAGE scene settling once the pinning is removed — objects held only by the frozen physics shift and fall.</p>

<h2>6 &middot; What's <i>not</i> the problem: mass &amp; friction</h2>
<p>The audit came back <i>against</i> the proposal's own hypotheses: SAGE's VLM masses are within the plausible range for <b>{within}/{ntot}</b> objects, and friction is moot for sliding (damping dominates). So the fix isn't grounding parameters — it's the <b>certification step</b>: certify under realistic physics and require reachable targets. A design for that manipulation-readiness critic is in the repo.</p>

<div class="note"><b>Honesty notes.</b> The manipulation success rates are under our arm/BC pipeline (the <i>contrast</i> is the robust claim). The RL curves are single-run. The angular cap is Isaac-validated; the simplified MuJoCo stepper's contact-separation behaviour is <i>not</i> faithful and is excluded. Isaac ran on a CPU fallback; the clean-vs-flagged contrast held steady 8→{inst['n_scenes']} scenes.</div>

<footer class="wrap">
 Full numbers, methods, and per-figure data: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/findings_summary.md">docs/findings_summary.md</a> &middot;
 project history: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/project_history.md">project_history.md</a> &middot;
 improved critic design: <a href="https://github.com/gc9616/sage-phy/blob/main/docs/improved_harness.md">improved_harness.md</a> &middot;
 code &amp; data: <a href="https://github.com/gc9616/sage-phy">github.com/gc9616/sage-phy</a>
</footer>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
