# data/

Small hand-built tables live here and are committed. Large downloads (ABO, SAGE-10k) are git-ignored.

| File | What | Built | Source |
|---|---|---|---|
| `materials.csv` | Friction and restitution ranges and density for each material class | Nov 29 | See sourcing note below. |
| `material_keywords.json` | `{"keyword": "material_class"}` for the keyword map | Nov 25 | Hand-built |
| `type_map.json` | `{"SAGE object type": "ABO product_type"}` (about 15 categories) | Nov 24 | Hand-matched |
| `abo_densities.json` | Density P5 / P50 / P95 per ABO category | Nov 24 | Run `python -m sage_phy abo-densities` |
| `abo/` | ABO listings metadata (`listings/metadata/*.json.gz`) | Nov 22–23 | ABO download (git-ignored) |
| `sage/` | SAGE-10k `kits/` and the 15 candidate scenes | Nov 23 | SAGE-10k (git-ignored) |
| `layouts_grounded/` | Copies of the layouts written by the assigner | Nov 26 | Assigner output (git-ignored) |

Don't fill in material values from memory. Every row must trace back to the cited table.

## materials.csv sourcing

SceneSmith's published table (github.com/nepfaff/scenesmith, `scenesmith/agent_utils/data/materials.yaml`,
confirmed by reading the source directly) gives a single scalar friction value and density per material
class, with **no restitution field anywhere in SceneSmith's code or output** (grepped the full repo,
including generated SDF files: zero matches for "restitution"). This differs from the proposal's
description ("friction and restitution ranges... from SceneSmith's table"); the actual source has no
range and no restitution.

- `friction_median` for each class is SceneSmith's exact cited value. `friction_lo`/`friction_hi` are
  +/-20% around it, a stated assumption (not from SceneSmith) made because the assigner needs a range
  to sample from.
- `restitution`: SceneSmith specifies none. Three classes are cited from the Rocscience/RocFall
  coefficient-of-restitution reference table (rocscience.com, rockfall-on-slope normal restitution,
  "RN"): `wood` (Wood platform 45 deg, RN 0.384 +/- 0.133), `concrete` (Concrete inverse calc., Japan,
  RN 0.480, spread from the Japan concrete entry's +/-0.190), and `stone` (analogy to "most
  bedrock/boulder fields," Pfeiffer & Higgens, RN 0.33-0.37 -- a rockfall-slope analogy, not a literal
  material match). The remaining 16 classes (cardboard, rubber, plastic, ceramic, glass, leather,
  steel, aluminum, foam, fruit, silicone, cork, clay, carbon_fiber, fabric, paper) have no match in
  that table at all; their restitution values are engineering-judgment estimates based on known
  material stiffness/elasticity, not cited to any source. Report this as a limitation.
