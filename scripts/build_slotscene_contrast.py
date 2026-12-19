"""Rebuild results/web/slotscene_contrast.html as a self-contained page (GIFs base64-embedded)
showing the IN-SCENE slotting contrast with the tall stacked-book neighbours: grounded success vs
SAGE-physics failure, plus the matched-budget result table. Numbers come from
results/report_data/slotscene_summary.json.

    .venv-rl/Scripts/python scripts/build_slotscene_contrast.py
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REB = ROOT / "results" / "slotscene_rebuild"
OUT = ROOT / "results" / "web" / "slotscene_contrast.html"
summary = json.loads((ROOT / "results/report_data/slotscene_summary.json").read_text())


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


def cell(phys, agent):
    s = summary[f"slotscene_{phys}_{agent}"]
    return f'{s["success_rate"]}<br><span class="y">{s["mean_yaw_err_deg"]}° yaw err</span>'


g_gif, s_gif = b64(REB / "seed9000.gif"), b64(REB / "seed9000_sage.gif")
g_strip, s_strip = b64(REB / "seed9000_strip.png"), b64(REB / "seed9000_sage_strip.png")

html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>In-scene slotting: grounded vs SAGE physics</title>
<style>
 body{{font-family:system-ui,Arial,sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
 h1{{font-size:22px}} h2{{font-size:16px;margin-top:28px}}
 .row{{display:flex;gap:18px;flex-wrap:wrap}} .col{{flex:1;min-width:320px}}
 .card{{border:1px solid #ddd;border-radius:10px;padding:12px;background:#fafafa}}
 .ok{{border-color:#2e7d32}} .bad{{border-color:#c62828}}
 img{{max-width:100%;border-radius:6px;display:block}}
 table{{border-collapse:collapse;margin:10px 0;width:100%}}
 th,td{{border:1px solid #ccc;padding:8px 10px;text-align:center}} th{{background:#f0f0f0}}
 td.g{{background:#e8f5e9;font-weight:600}} td.s{{background:#ffebee;font-weight:600}}
 .y{{color:#666;font-size:12px;font-weight:400}} .cap{{color:#555;font-size:13px}}
 .tag{{font-weight:600}} .tag.ok{{color:#2e7d32}} .tag.bad{{color:#c62828}}
</style></head><body>
<h1>Rotation-dependent slotting, inside a real reconstructed SAGE scene</h1>
<p class="cap">Insert a real 24&times;2.5&nbsp;cm book into a tight gap between two tall stacked-book
neighbours &mdash; the fit requires a ~90&deg; reorientation. Identical arm, scene, behaviour-cloning
pipeline and training budget (200 demo episodes, 600 epochs) for both columns; <b>only the physics
backend differs</b>. SAGE pins <code>MaxAngularVelocity&nbsp;=&nbsp;0.5&nbsp;&deg;/s</code>.</p>

<table>
<tr><th>in-scene slot</th><th>scripted expert</th><th>BC (learned)</th></tr>
<tr><td><b>grounded physics</b></td><td class="g">{cell('grounded','expert')}</td><td class="g">{cell('grounded','bc')}</td></tr>
<tr><td><b>SAGE physics</b></td><td class="s">{cell('sage','expert')}</td><td class="s">{cell('sage','bc')}</td></tr>
</table>
<p class="cap">Under real physics the task is fully solvable <i>and</i> learnable; under SAGE physics
it is unsolvable even for the hand-scripted expert, so there is nothing to learn. Collecting 200
SAGE episodes yielded only 17/200 (8.5%) expert successes.</p>

<div class="row">
 <div class="col card ok"><h2><span class="tag ok">grounded &#10003;</span> book rotates &amp; slots in</h2>
  <img src="data:image/gif;base64,{g_gif}" alt="grounded success">
  <img src="data:image/png;base64,{g_strip}" alt="grounded filmstrip" style="margin-top:8px">
 </div>
 <div class="col card bad"><h2><span class="tag bad">SAGE &#10007;</span> cap throttles the turn &rarr; topples</h2>
  <img src="data:image/gif;base64,{s_gif}" alt="sage failure">
  <img src="data:image/png;base64,{s_strip}" alt="sage filmstrip" style="margin-top:8px">
 </div>
</div>
<p class="cap">Same seed, same expert commands. Left: the book is picked, rotated ~90&deg;, carried
over and slotted upright between the neighbours. Right: the 0.5&nbsp;&deg;/s angular cap strangles
the reorientation, so the book reaches the gap still crosswise, cannot fit, and topples.</p>
<p class="cap">Data: <code>results/report_data/slotscene_per_seed.csv</code> (80 rows) &middot;
<code>slotscene_summary.json</code>. Reproduce: <code>scripts/collect_slotscene_data.py</code>.</p>
</body></html>"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
