"""Build wall.html (repo root) — the 53-scene instability wall, self-contained (Pages can't serve the
LFS gifs, so each is downscaled + base64-embedded). Left = SAGE as generated; right = critic-culled;
both settled under identical realistic physics.

    .venv-rl/Scripts/python scripts/build_wall.py
"""
import base64, io
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GIFS = ROOT / "results" / "web" / "gifs"
OUT = ROOT / "wall.html"


def gif(p, width=300, stride=3, max_frames=24):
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


paths = sorted(GIFS.glob("*.gif"))
print(f"embedding {len(paths)} scene gifs…", flush=True)
cards = []
for i, p in enumerate(paths):
    cards.append(f'<div class="card"><img loading="lazy" src="{gif(p)}"><div class="cap">{p.stem[9:]}</div></div>')
    print(f"  {i+1}/{len(paths)} {p.stem}", flush=True)
grid = "\n".join(cards)

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Instability wall — {len(paths)} scenes</title>
<style>
 :root{{--ink:#15181d;--mut:#5b6472;--bg:#fff;--card:#f5f6f8;--line:#e3e6ea;--accent:#0072B2;--bad:#D55E00;--good:#1b7f3b}}
 @media(prefers-color-scheme:dark){{:root{{--ink:#e8ebf0;--mut:#9aa3b2;--bg:#0f1216;--card:#171b21;--line:#272c34;--accent:#4aa3e0;--bad:#ff8a4c;--good:#58c07a}}}}
 *{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}}
 .bar{{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line)}}
 .bar .in{{max-width:1240px;margin:0 auto;display:flex;align-items:center;gap:22px;flex-wrap:wrap;padding:11px 22px}}
 .bar .brand{{font-weight:700;margin-right:auto}} .bar a{{color:var(--mut);text-decoration:none;font-size:14px;padding:4px 2px}} .bar a:hover{{color:var(--accent)}} .bar a.on{{color:var(--ink);font-weight:600}}
 header{{max-width:1000px;margin:0 auto;padding:34px 22px 6px}}
 h1{{font-size:27px;margin:0 0 8px;letter-spacing:-.4px}}
 .sub{{color:var(--mut);font-size:14px;margin:0 0 14px}}
 .key{{display:inline-block;margin-right:18px;font-size:13px}} .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:middle}}
 .cond{{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:13px 16px;font-size:13.5px;color:var(--mut)}}
 .cond b{{color:var(--ink)}} .cond code{{color:var(--accent);font-family:ui-monospace,monospace;font-size:12.5px}}
 .grid{{max-width:1240px;margin:0 auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;padding:16px 22px 48px}}
 .card{{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}
 .card img{{width:100%;display:block}} .cap{{padding:6px 9px;font-size:11px;color:var(--mut);font-family:ui-monospace,monospace}}
 a{{color:var(--accent)}}
</style></head><body>
<div class="bar"><div class="in">
 <span class="brand">Grounding SAGE's Physics</span>
 <a href="index.html">Findings</a>
 <a href="wall.html" class="on">53-scene wall</a>
 <a href="https://github.com/gc9616/sage-phy/blob/main/docs/findings_summary.md">Full report</a>
</div></div>
<header>
 <h1>Instability wall — {len(paths)} scenes under real physics</h1>
 <div class="sub">
  <span class="key"><span class="sw" style="background:var(--bad)"></span>SAGE as generated (full object set)</span>
  <span class="key"><span class="sw" style="background:var(--good)"></span>SAGE-phy (critic-flagged objects removed)</span>
 </div>
 <div class="cond">
  SAGE certifies every scene as statically stable — but that check runs under SAGE's own
  <b>non-physical</b> physics (friction 10²⁰, damping 10, a 0.5&nbsp;m/s velocity cap) that freezes
  everything in place. Here each scene is <b>settled under ordinary, realistic physics</b> instead.
  Both sides of every clip run the <b>same realistic physics</b>; the <b>only</b> difference is the
  object set — <b>left</b> keeps SAGE's full scene, <b>right</b> removes the objects our critic flags.
  So any motion on the left is instability SAGE's static critic certified as fine.<br>
  <b>Boxes, not meshes:</b> each object is a box at its layout dimensions (a speed tradeoff at this
  scale), so this figure is a mild upper bound on the violence — the faithful real-mesh magnitudes
  are the Isaac numbers on the <a href="index.html#instab">findings page</a> (median drift 0.23 cm
  flagged vs 0.01 cm clean; flagged objects destabilize at 2.4–2.9×).
 </div>
</header>
<div class="grid">
{grid}
</div>
</body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
