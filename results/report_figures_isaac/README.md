# Curated faithful Isaac Sim figures (real meshes)

Hand-picked from `results/isaac/` — only the self-explanatory ones. These are **Isaac Sim 5.0,
SAGE's native backend, real SAGE meshes** (the faithful engine), suitable for the report/slides.
The many abstract red-HIGHLIGHT close-ups and redundant angle/sideview variants were left out
(too zoomed / hard to read without context).

| file | what it shows | suggested caption |
|---|---|---|
| `isaac_realscene_establishing.png` | A real SAGE kitchen-island scene loaded in Isaac with real meshes (pot, oil bottle, Dutch oven, books, cutting board on the island). | "A SAGE scene rendered in its native Isaac Sim backend with real meshes." |
| `isaac_realscene_angle2.png` | Same scene, alternate angle (cleaner read of the island + objects). | Alternate establishing shot. |
| `isaac_realscene_settle.gif` | The same scene settled under **realistic physics** (SAGE's pinning removed) — objects that were only held in place by the caps/pinning shift and fall. | "Under realistic physics, objects SAGE certified as stable move/fall (Isaac, real meshes)." |
| `isaac_placement_falls_sidebyside.png` | Left: a SAGE-placed object on a cabinet top. Right: after settling under real physics it has fallen onto the seat below. | "A SAGE-certified placement that fails under realistic physics." (darker scene; crop/brighten if needed) |

Backing data for the phenomenon these illustrate: §I of `docs/findings_summary.md`
(`results/report_data/isaac_instability_*`, 189 scenes / 11,434 objects).
