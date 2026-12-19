import mujoco, numpy as np
XML="""
<mujoco><option timestep="0.004" gravity="0 0 -9.81"/>
<worldbody>
  <geom type="plane" size="1 1 0.1" rgba="0.3 0.3 0.35 1"/>
  <light pos="0 0 2"/>
  <body pos="0 0 0.1"><freejoint/><geom type="box" size="0.035 0.035 0.1" mass="0.4" rgba="0.3 0.7 0.5 1"/></body>
</worldbody></mujoco>"""
m=mujoco.MjModel.from_xml_string(XML); d=mujoco.MjData(m)
try:
    r=mujoco.Renderer(m, 240, 320)
    mujoco.mj_forward(m,d); r.update_scene(d); img=r.render()
    print("RENDER OK shape", img.shape, "mean", round(float(img.mean()),1))
except Exception as e:
    print("RENDER FAIL:", type(e).__name__, str(e)[:160])
