import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from scipy.optimize import minimize
from hand import *
m = athlete().compile(); d = mujoco.MjData(m)
d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
js = JOINTS[12:]; S = np.array([STAND[j] for j in js])
def tip(x):
    for j, v in zip(js, x): d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d); return d.site("th_tip").xpos.copy()
for h in (.10, .115, .13):
    best = None
    def cost(x, full=False):
        c = 0
        for s, w in ((1, 3), (.66, 1), (.33, 1)):       # tip should also be below the palm's back edge on the way up
            t = tip(S + s * (np.array(x) - S)); z = -(STAND_H + s * (h - STAND_H)) + .012
            c += w * ((t[2] - z) ** 2 + .3 * max(0, t[0] + .07) ** 2 + .1 * max(0, abs(t[1] + .035) - .02) ** 2)
        return 1e4 * c + .003 * np.sum((np.array(x) - S) ** 2)
    for _ in range(60):
        r = minimize(cost, [np.random.uniform(*m.joint(j).range) for j in js], bounds=[m.joint(j).range for j in js])
        if best is None or r.fun < best.fun: best = r
    print(h, round(best.fun, 3), np.round(best.x, 2), [np.round(tip(S + s * (best.x - S)) * 1000).tolist() for s in (1, .66, .33)])
