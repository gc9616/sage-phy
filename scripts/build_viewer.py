"""Assemble a self-contained interactive gallery of our grounded scene selection
(results/web/viewer.html).

Inlines three.js + OrbitControls + GLTFLoader and embeds each scene's .glb (base64), so the page
works by just opening it -- no server, no internet, no external requests. A dropdown switches
scenes; drag to orbit, scroll to zoom. Objects are colour-coded by the critic: grey furniture,
green usable manipulands, red culled hazards (see scripts/export_glb.py).

    python scripts/export_glb.py ...   # produce the .glb files first
    python scripts/build_viewer.py
"""
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "results/web"
LIB = WEB / "lib"

# our grounded-scene selection: (dropdown label, glb stem in results/web)
# produced by scripts/build_viewer_glbs.py (real SAGE meshes, green manipulands / grey furniture)
SCENES = [
    ("Dining table — grounded", "view_dining"),
    ("Sideboard — grounded", "view_sideboard"),
    ("Kitchen — grounded", "view_kitchen"),
    ("Cup island — dense clutter", "view_cupisland"),
]


def js(name):
    return (LIB / name).read_text(encoding="utf-8", errors="ignore")


def b64(stem):
    p = WEB / f"{stem}.glb"
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else None


present = [(l, s, b64(s)) for l, s in SCENES if b64(s)]
scenes_js = ",\n".join(f'{{label:{l!r}, b64:"{d}"}}' for l, s, d in present)

VIEWER_JS = r"""
const SCENES = [__SCENES__];
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x12131a);
const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.01, 500);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.0));
const key = new THREE.DirectionalLight(0xffffff, 1.5); key.position.set(4, 7, 3); scene.add(key);
const fill = new THREE.DirectionalLight(0x8899ff, 0.5); fill.position.set(-4, 3, -3); scene.add(fill);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const loader = new THREE.GLTFLoader();
let current = null;

function b64buf(b){ const s=atob(b), a=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i); return a.buffer; }

function frame(obj){
  const box = new THREE.Box3().setFromObject(obj);
  const sph = box.getBoundingSphere(new THREE.Sphere());
  controls.target.copy(sph.center);
  const dist = sph.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov/2)) * 1.15;
  const dir = new THREE.Vector3(1, 0.75, 1).normalize();
  camera.position.copy(sph.center).add(dir.multiplyScalar(dist));
  camera.near = sph.radius/100; camera.far = sph.radius*40; camera.updateProjectionMatrix();
  controls.update();
}

function show(i){
  if (current) scene.remove(current);
  loader.parse(b64buf(SCENES[i].b64), "", (gltf)=>{
    current = gltf.scene;
    current.rotation.x = -Math.PI/2;   // SAGE z-up -> three.js y-up
    current.traverse(o=>{ if(o.isMesh && o.material){
      o.material.vertexColors = true; o.material.metalness = 0.0;
      o.material.roughness = 0.92; o.material.needsUpdate = true; }});
    scene.add(current); frame(current);
  }, (e)=>console.error("glb parse error", e));
}

const sel = document.getElementById("scene");
SCENES.forEach((s,i)=>{ const o=document.createElement("option"); o.value=i; o.textContent=s.label; sel.appendChild(o); });
sel.onchange = ()=> show(+sel.value);
show(0);
addEventListener("resize", ()=>{ camera.aspect=innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); });
(function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
"""

HTML = f"""<meta charset="utf-8">
<title>SAGE grounded-scene viewer</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#12131a;font-family:system-ui,sans-serif}}
  #nav{{position:fixed;top:0;left:0;right:0;z-index:20;background:#0d0e13ee;border-bottom:1px solid #2a2c36;
    padding:9px 14px;color:#cfd2dc;font-size:13px;display:flex;gap:16px;align-items:center}}
  #nav a{{color:#9aa;text-decoration:none;padding:3px 8px;border-radius:6px}}
  #nav a.on{{background:#3a4cff;color:#fff}}
  #ui{{position:fixed;top:46px;left:12px;z-index:10;display:flex;gap:10px;align-items:center}}
  #legend{{top:46px !important}}
  select{{background:#23252e;color:#eee;border:1px solid #444;border-radius:7px;padding:8px 10px;font-size:14px}}
  #legend{{position:fixed;top:12px;right:12px;z-index:10;color:#aab;font-size:12px;
    background:#1b1c24cc;border:1px solid #333;border-radius:7px;padding:8px 10px;line-height:1.7}}
  .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:middle}}
  #hint{{position:fixed;bottom:12px;left:12px;z-index:10;color:#777;font-size:12px}}
</style>
<div id="nav"><b>SAGE manipulation-readiness</b>
  <a href="results.html">Results</a><a href="wall.html">Instability wall</a><a href="viewer.html" class="on">Scene gallery</a></div>
<div id="ui"><select id="scene"></select></div>
<div id="legend">
  <div><span class="sw" style="background:#5ac878"></span>graspable manipuland</div>
  <div><span class="sw" style="background:#e64646"></span>culled by our critic (falls under real physics)</div>
  <div><span class="sw" style="background:#9698a0"></span>furniture / wall &amp; ceiling fixture</div>
  <div style="margin-top:4px;color:#889">real SAGE meshes · coloured by the critic</div>
</div>
<div id="hint">drag to orbit · scroll to zoom · right-drag to pan</div>
<script>{js('three.min.js')}</script>
<script>{js('OrbitControls.js')}</script>
<script>{js('GLTFLoader.js')}</script>
<script>{VIEWER_JS.replace('__SCENES__', scenes_js)}</script>
"""

(WEB / "viewer.html").write_text(HTML, encoding="utf-8")
print(f"wrote results/web/viewer.html ({len(HTML)/1e6:.2f} MB); scenes: {[s for _,s,_ in present]}")
