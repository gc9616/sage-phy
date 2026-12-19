"""Build the demo-day GIF wall (results/web/wall.html): every scene as a side-by-side animation,
SAGE (raw, objects fall) vs SAGE-phy (our cull+ground, stable). References gifs/*.gif relatively
(served from results/web/), with the shared nav.

    python rl/build_gif_wall.py
"""
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "results/web"
gifs = sorted((WEB / "gifs").glob("*.gif"))
cards = "\n".join(
    f'<div class="card"><img loading="lazy" src="gifs/{g.name}"><div class="cap">{g.stem[9:]}</div></div>'
    for g in gifs)

HTML = f"""<meta charset="utf-8"><title>SAGE vs SAGE-phy — {len(gifs)} scenes</title>
<style>
  body{{margin:0;background:#101119;color:#dfe2ea;font-family:system-ui,sans-serif}}
  #nav{{position:sticky;top:0;z-index:20;background:#0d0e13ee;border-bottom:1px solid #2a2c36;
    padding:9px 14px;display:flex;gap:16px;align-items:center}}
  #nav a{{color:#9aa;text-decoration:none;padding:3px 8px;border-radius:6px}}
  #nav a.on{{background:#3a4cff;color:#fff}}
  header{{padding:16px 18px}}
  h1{{margin:0 0 4px;font-size:20px}} .sub{{color:#8b8f9c;font-size:14px}}
  .key{{display:inline-block;margin-right:16px}} .sw{{display:inline-block;width:11px;height:11px;
    border-radius:2px;margin-right:5px;vertical-align:middle}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px;padding:0 16px 40px}}
  .card{{background:#181a22;border:1px solid #262833;border-radius:8px;overflow:hidden}}
  .card img{{width:100%;display:block}} .cap{{padding:6px 8px;font-size:11px;color:#8b8f9c;
    font-family:ui-monospace,monospace}}
  .cond{{margin:10px 16px 0;background:#15161e;border:1px solid #262833;border-left:3px solid #3a4cff;
    border-radius:8px;padding:12px 16px;max-width:1000px;font-size:13.5px;line-height:1.6;color:#b9bdc9}}
  .cond b{{color:#dfe2ea}} .cond code{{color:#9fb7ff;font-family:ui-monospace,monospace;font-size:12.5px}}
</style>
<div id="nav"><b>SAGE manipulation-readiness</b>
  <a href="results.html">Results</a><a href="viewer.html">Scene gallery</a>
  <a href="wall.html" class="on">Instability wall</a></div>
<header>
  <h1>Instability wall — what SAGE's frozen physics is hiding ({len(gifs)} scenes)</h1>
  <div class="sub">
    <span class="key"><span class="sw" style="background:#8a2a2a"></span>SAGE as generated (full object set)</span>
    <span class="key"><span class="sw" style="background:#2a7d4e"></span>SAGE-phy (critic-flagged objects removed)</span>
  </div>
  <div class="cond">
    SAGE certifies every scene as statically stable — but that check runs under
    SAGE's own <b>non-physical</b> physics (friction 10²⁰, damping 10, a 0.5&nbsp;m/s velocity cap) that
    freezes everything in place. Here we drop that frozen physics and let each scene <b>settle under
    ordinary, realistic physics</b> instead.<br>
    <b>Controlled comparison:</b> both sides run the <b>exact same realistic physics</b> (uncapped,
    light damping, ~1.6&nbsp;s settle; MuJoCo box reconstruction at SAGE's own layout positions). The
    <b>only</b> difference is the object set — <b>left</b> keeps SAGE's full scene, <b>right</b> removes
    the objects our critic flags (those that drift &gt;15&nbsp;cm once physics is real). So any motion you
    see on the left is instability SAGE's static critic certified as fine; the right shows the scene our
    critic hands back. Wall- and ceiling-mounted fixtures (paintings, clocks, mirrors, sconces) are held
    static on both sides — they are fixed to the wall in the real scene, so they are not treated as
    free bodies or counted as fallers.<br>
    <b>Why boxes, not the real meshes:</b> every object here is a box sized to its layout dimensions,
    not its actual mesh. That's not a hardware limit — Isaac Sim handles the real meshes fine for a
    single scene (that's what the plate-falling clip and the ablations use). It's a speed tradeoff at
    this scale: a box needs no prep, since its dimensions are already in SAGE's own layout file, and
    settling one scene this way takes a fraction of a second. The real meshes across all 2,268 objects
    here have never been converted into collision shapes MuJoCo can use — that conversion (one-time,
    per object) is what we skipped to be able to settle, cull, train, and render 53 scenes instead of
    one. The cost: boxes over-approximate the real geometry, so this figure is a mild upper bound —
    see the Isaac faithfulness check (6 of 19 movers before cull, 0 of 13 after) for the real-mesh number
    on one scene.
  </div>
</header>
<div class="grid">
{cards}
</div>
"""
(WEB / "wall.html").write_text(HTML, encoding="utf-8")
print(f"wrote results/web/wall.html with {len(gifs)} scenes")
