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
</style>
<div id="nav"><b>SAGE manipulation-readiness</b>
  <a href="viewer.html">Scene gallery</a><a href="physics.html">Physics demo</a>
  <a href="wall.html" class="on">Instability wall</a></div>
<header>
  <h1>SAGE vs SAGE-phy under real physics — {len(gifs)} scenes</h1>
  <div class="sub">
    <span class="key"><span class="sw" style="background:#8a2a2a"></span>SAGE (as generated): objects fall / go unstable under realistic physics</span>
    <span class="key"><span class="sw" style="background:#2a7d4e"></span>SAGE-phy (our cull + grounding): stable, usable for manipulation</span>
  </div>
  <div class="sub" style="margin-top:6px">Each clip settles the scene under realistic physics. Left keeps SAGE's placement; right removes the objects our critic flags.</div>
</header>
<div class="grid">
{cards}
</div>
"""
(WEB / "wall.html").write_text(HTML, encoding="utf-8")
print(f"wrote results/web/wall.html with {len(gifs)} scenes")
