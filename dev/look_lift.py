import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from PIL import Image
from hand import *
from events.lift import *
m = Event.model(); m.vis.headlight.ambient[:] = .5; d = mujoco.MjData(m)
pose(m, d, CROUCH, (0, 0, START_H + .002)); b = m.jnt_qposadr[m.joint("barbell").id]
d.qpos[b:b+7] = [BAR_X, BAR_Y, START_H + .002 + SADDLE_Z + .0005, 1, 0, 0, 0]
def shot():
    r = mujoco.Renderer(m, 480, 640); c = mujoco.MjvCamera(); c.lookat[:] = [0, -.03, .08]; c.azimuth, c.elevation, c.distance = 150, -15, .6
    r.update_scene(d, c); im = r.render().copy(); r.close(); return im
mujoco.mj_forward(m, d); ims = [shot()]
for k, v in STAND.items(): d.ctrl[m.actuator(k + "_act").id] = v
for _ in range(2):
    mujoco.mj_step(m, d, 400); ims.append(shot()); print("palm", d.qpos[:3], "bar", d.qpos[b:b+3], "ncon", d.ncon, "nefc", d.nefc)
Image.fromarray(np.hstack(ims)).save(sys.argv[1])
