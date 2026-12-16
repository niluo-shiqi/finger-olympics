"""Quick look: does the hand stand up by itself, and what does it look like?"""
import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from PIL import Image
from hand import *
spec = athlete()
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], contype=WORLD, conaffinity=HAND, rgba=[.7,.75,.8,1], friction=[1,.005,.0001])
spec.worldbody.add_light(pos=[0, -.5, 1.5], dir=[0, .3, -1], castshadow=True)
m = spec.compile(); d = mujoco.MjData(m)
def shot(az=130, el=-20, dist=.45, col=False, look=None):
    r = mujoco.Renderer(m, 480, 640); c = mujoco.MjvCamera(); c.lookat[:] = d.xipos[1] if look is None else look; c.azimuth, c.elevation, c.distance = az, el, dist
    o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[0] = 1; o.geomgroup[1] = 1; o.geomgroup[3] = col
    if col: o.geomgroup[1] = 0
    r.update_scene(d, c, o); im = r.render().copy(); r.close(); return im
ims = []
pose(m, d, ARROW, (0, 0, .2)); mujoco.mj_forward(m, d)
for i in range(d.ncon): print("contact", m.geom(d.contact[i].geom1).name, m.geom(d.contact[i].geom2).name, d.contact[i].dist)
ims += [shot(), shot(col=True), shot(90, 0)]
mujoco.mj_resetData(m, d)
pose(m, d, STAND, (0, 0, STAND_H)); mujoco.mj_forward(m, d)
print("tips", {f: np.round(d.site(f + "_tip").xpos * 1000).tolist() for f in FINGERS}, "com", np.round(d.subtree_com[1] * 1000))
ims += [shot(), shot(col=True), shot(90, 0)]
mujoco.mj_step(m, d, 1000)
print("after 2 s: palm height mm", d.xpos[1, 2] * 1000, "up", d.xmat[1].reshape(3, 3)[2, 2], "torque", np.round(d.actuator_force, 2), "ncon", d.ncon)
for i in range(d.ncon): print("contact", m.geom(d.contact[i].geom1).name, m.geom(d.contact[i].geom2).name)
ims += [shot(), shot(col=True), shot(90, 0)]
Image.fromarray(np.vstack([np.hstack(ims[i:i + 3]) for i in (0, 3, 6)])).save(sys.argv[1])
