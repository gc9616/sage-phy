"""Build the interactive physics demo (results/web/physics.html): a tabletop of objects you can
knock over, with a SAGE-vs-grounded toggle that makes the headline finding hands-on.

SAGE physics  : angular velocity clamped to 0.5 rad/s + heavy damping -> objects barely tip
                (this is what SAGE's MaxAngularVelocity=0.5 + damping 10 do).
Grounded      : no cap, light damping -> objects tip, topple and roll like real objects.

Self-contained: inlines three.js + OrbitControls + cannon.js, no server/internet needed.
    python scripts/build_physics_demo.py
"""
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "results/web"
LIB = WEB / "lib"


def js(n):
    return (LIB / n).read_text(encoding="utf-8", errors="ignore")


DEMO_JS = r"""
// ---------- three.js scene ----------
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14151c);
const camera = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.01, 100);
camera.position.set(1.4, 1.1, 1.4);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(innerWidth, innerHeight); renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.outputEncoding = THREE.sRGBEncoding; document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.0));
const key=new THREE.DirectionalLight(0xffffff,1.3); key.position.set(3,6,2); scene.add(key);
const controls=new THREE.OrbitControls(camera, renderer.domElement); controls.enableDamping=true;
controls.target.set(0,0.4,0);

// ---------- cannon world ----------
const world = new CANNON.World(); world.gravity.set(0,-9.82,0);
world.broadphase = new CANNON.NaiveBroadphase(); world.solver.iterations = 20;
const groundMat = new CANNON.Material("g"), objMat = new CANNON.Material("o");
world.addContactMaterial(new CANNON.ContactMaterial(groundMat, objMat, {friction:0.5, restitution:0.0}));

// table top
const tableY = 0.4, tableHalf = 0.5;
const tableBody = new CANNON.Body({mass:0, material:groundMat});
tableBody.addShape(new CANNON.Box(new CANNON.Vec3(tableHalf, 0.02, tableHalf)));
tableBody.position.set(0, tableY, 0); world.addBody(tableBody);
const tableMesh = new THREE.Mesh(new THREE.BoxGeometry(tableHalf*2,0.04,tableHalf*2),
  new THREE.MeshStandardMaterial({color:0x6b5844, roughness:0.9}));
tableMesh.position.copy(tableBody.position); scene.add(tableMesh);
const legGeo=new THREE.CylinderGeometry(0.02,0.02,tableY);
[[tableHalf-0.06,tableHalf-0.06],[-(tableHalf-0.06),tableHalf-0.06],
 [tableHalf-0.06,-(tableHalf-0.06)],[-(tableHalf-0.06),-(tableHalf-0.06)]].forEach(([x,z])=>{
  const l=new THREE.Mesh(legGeo,new THREE.MeshStandardMaterial({color:0x5a4a38}));
  l.position.set(x,tableY/2,z); scene.add(l);});

// ---------- objects: a bottle, a book, two cups ----------
const bodies=[], meshes=[];
function addObj(kind,x,z,color){
  let shape, mesh, mass;
  if(kind==="bottle"){ const r=0.035,h=0.22; mass=0.4;
    shape=new CANNON.Cylinder(r,r,h,16);
    mesh=new THREE.Mesh(new THREE.CylinderGeometry(r,r,h,20),
      new THREE.MeshStandardMaterial({color,roughness:0.4,metalness:0.1}));
  } else if(kind==="book"){ const w=0.16,hh=0.03,d=0.22; mass=0.5;
    shape=new CANNON.Box(new CANNON.Vec3(w/2,hh/2,d/2));
    mesh=new THREE.Mesh(new THREE.BoxGeometry(w,hh,d),
      new THREE.MeshStandardMaterial({color,roughness:0.8}));
  } else { const r=0.04,h=0.09; mass=0.2;   // cup
    shape=new CANNON.Cylinder(r,r*0.8,h,16);
    mesh=new THREE.Mesh(new THREE.CylinderGeometry(r,r*0.8,h,20),
      new THREE.MeshStandardMaterial({color,roughness:0.5}));
  }
  const b=new CANNON.Body({mass,material:objMat}); b.addShape(shape);
  const hy = (kind==="book")?0.015:(kind==="bottle"?0.11:0.045);
  b._hy = hy;
  b.position.set(x, tableY+0.02+hy, z);
  b.linearDamping=0; b.angularDamping=0; world.addBody(b);
  scene.add(mesh); bodies.push(b); meshes.push(mesh); b._home=b.position.clone();
}
addObj("bottle",-0.22,0,0x3b7d4f);
addObj("book",0.0,-0.2,0x9c4a3b);
addObj("cup",0.18,0.05,0xccc0b0);
addObj("cup",0.25,-0.18,0xb0c0cc);

// ---------- SAGE vs grounded ----------
let mode="sage";   // 'sage' | 'grounded'
const SAGE_ANG_CAP = 0.5, SAGE_LIN_CAP = 0.5;   // SAGE's MaxAngular/LinearVelocity
function applyMode(){
  for(const b of bodies){
    if(mode==="sage"){ b.linearDamping=0.9; b.angularDamping=0.9; }
    else { b.linearDamping=0.0; b.angularDamping=0.05; }
  }
  document.getElementById("mode").textContent =
    mode==="sage" ? "SAGE physics (objects can't tip)" : "Grounded physics (objects tip & roll)";
  document.getElementById("toggle").classList.toggle("grounded", mode==="grounded");
}
function clampSAGE(b){   // SAGE's velocity caps: throttle rotation & sliding to near-frozen
  if(mode!=="sage") return;
  const a=b.angularVelocity; const am=a.length();
  if(am>SAGE_ANG_CAP){ const s=SAGE_ANG_CAP/am; a.x*=s;a.y*=s;a.z*=s; }
  const v=b.velocity; const vm=v.length();
  if(vm>SAGE_LIN_CAP){ const s=SAGE_LIN_CAP/vm; v.x*=s;v.y*=s;v.z*=s; }
}

// ---------- knock + mouse shove ----------
// Apply a gentle HORIZONTAL impulse at a point ABOVE each object's centre (applyLocalImpulse,
// so the point is relative to the body -- not a world point, which earlier gave a huge lever
// arm and launched objects). Scaled by mass so a nudge tips, not explodes.
function nudge(b, dirx, dirz, strength){
  b.wakeUp();
  const s = b.mass * strength;                 // ~0.4 m/s of horizontal speed
  const topY = (b._hy || 0.05) * 0.9;          // lever point near the object's top -> tipping torque
  b.applyLocalImpulse(new CANNON.Vec3(dirx*s, 0, dirz*s), new CANNON.Vec3(0, topY, 0));
}
function knock(){
  for(const b of bodies){
    const a = Math.random()*Math.PI*2;
    nudge(b, Math.cos(a), Math.sin(a), 0.45);
  }
}
function reset(){ for(const b of bodies){ b.position.copy(b._home);
  b.velocity.set(0,0,0); b.angularVelocity.set(0,0,0);
  b.quaternion.set(0,0,0,1); b.wakeUp(); } }

// mouse: click an object and drag to shove it (horizontal, screen-right mapped to world)
const ray=new THREE.Raycaster(), ndc=new THREE.Vector2(); let picked=null, downXY=null;
renderer.domElement.addEventListener("pointerdown",e=>{
  ndc.x=(e.clientX/innerWidth)*2-1; ndc.y=-(e.clientY/innerHeight)*2+1;
  ray.setFromCamera(ndc,camera); const hit=ray.intersectObjects(meshes)[0];
  if(hit){ picked=meshes.indexOf(hit.object); downXY=[e.clientX,e.clientY]; controls.enabled=false; }
});
addEventListener("pointerup",e=>{
  if(picked!=null && downXY){ const dx=(e.clientX-downXY[0])/innerWidth;
    const cr=new THREE.Vector3(); camera.getWorldDirection(cr);
    const right=new THREE.Vector3().crossVectors(cr,new THREE.Vector3(0,1,0)).normalize();
    const mag=Math.max(-1,Math.min(1,dx*4));
    nudge(bodies[picked], right.x*mag, right.z*mag, 0.6);
  }
  picked=null; downXY=null; controls.enabled=true;
});

// ---------- ui ----------
document.getElementById("toggle").onclick=()=>{ mode=(mode==="sage")?"grounded":"sage"; applyMode(); };
document.getElementById("knock").onclick=knock;
document.getElementById("reset").onclick=reset;
applyMode();

// ---------- loop ----------
const q=new THREE.Quaternion();
function loop(){ requestAnimationFrame(loop);
  world.step(1/60);
  for(const b of bodies) clampSAGE(b);
  for(let i=0;i<bodies.length;i++){ meshes[i].position.copy(bodies[i].position);
    meshes[i].quaternion.copy(bodies[i].quaternion); }
  controls.update(); renderer.render(scene,camera);
}
loop();
addEventListener("resize",()=>{ camera.aspect=innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth,innerHeight); });
"""

HTML = f"""<meta charset="utf-8"><title>SAGE vs grounded — interactive physics</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#14151c;font-family:system-ui,sans-serif}}
  #nav{{position:fixed;top:0;left:0;right:0;z-index:20;background:#0d0e13ee;border-bottom:1px solid #2a2c36;
    padding:9px 14px;color:#cfd2dc;font-size:13px;display:flex;gap:16px;align-items:center}}
  #nav a{{color:#9aa;text-decoration:none;padding:3px 8px;border-radius:6px}}
  #nav a.on{{background:#3a4cff;color:#fff}}
  #panel{{position:fixed;top:46px;left:12px;z-index:10;display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
  #mode{{top:46px !important}}
  button{{background:#2a2c36;color:#eee;border:1px solid #454;border-radius:8px;padding:9px 13px;
    font-size:14px;cursor:pointer}}
  #toggle{{background:#8a3b3b;border-color:#a44}} #toggle.grounded{{background:#2f7d4e;border-color:#3a9}}
  #mode{{position:fixed;top:12px;right:12px;z-index:10;color:#ddd;font-size:14px;background:#1b1c24cc;
    border:1px solid #333;border-radius:8px;padding:9px 12px}}
  #hint{{position:fixed;bottom:12px;left:12px;z-index:10;color:#888;font-size:12px}}
</style>
<div id="nav"><b>SAGE manipulation-readiness</b>
  <a href="results.html">Results</a><a href="wall.html">Instability wall</a><a href="physics.html" class="on">Physics demo</a></div>
<div id="panel">
  <button id="toggle">Toggle: SAGE ⇄ Grounded</button>
  <button id="knock">Knock the objects</button>
  <button id="reset">Reset</button>
</div>
<div id="mode"></div>
<div id="hint">Toggle physics, then "Knock" — under SAGE objects barely tip; grounded they topple.
  · drag an object to shove it · drag background to orbit</div>
<script>{js('three.min.js')}</script>
<script>{js('OrbitControls.js')}</script>
<script>{js('cannon.min.js')}</script>
<script>{DEMO_JS}</script>
"""
(WEB / "physics.html").write_text(HTML, encoding="utf-8")
print(f"wrote results/web/physics.html ({len(HTML)/1e6:.2f} MB)")
"""built"""
