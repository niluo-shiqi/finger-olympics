"""Find thumb angles that put the thumb tip behind the palm's middle, at the same height as the other fingertips."""
import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from scipy.optimize import minimize
from hand import *
m = athlete().compile(); d = mujoco.MjData(m)
def tips(x, f3):
    p = dict(STAND); p.update(f3); p.update(dict(zip(JOINTS[12:], x)))
    pose(m, d, p, (0, 0, 0)); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    return {f: d.site(f + "_tip").xpos.copy() for f in FINGERS}, d.subtree_com[1].copy(), p
for mcp, pip, dip in ((.95, .55, .35), (.7, .9, .3), (.5, 1.2, .2), (.8,.6,.2)):
    f3 = {f"{f}_{j}": v for f in ("if", "mf", "rf") for j, v in (("mcp", mcp), ("pip", pip), ("dip", dip))}
    best = None
    for _ in range(40):
        x0 = [np.random.uniform(*m.joint(j).range) for j in JOINTS[12:]]
        def cost(x):
            t, com, _ = tips(x, f3); z = t["mf"][2]
            return 1e4 * ((t["th"][0] + .085) ** 2 + (t["th"][1] + .03) ** 2 + (t["th"][2] - z) ** 2) + .05 * np.sum(np.square(x))
        r = minimize(cost, x0, bounds=[m.joint(j).range for j in JOINTS[12:]])
        if best is None or r.fun < best.fun: best = r
    t, com, p = tips(best.x, f3)
    h = -t["mf"][2] + .012
    d2 = mujoco
    print((mcp, pip, dip), "thumb", np.round(best.x, 2), "cost", round(best.fun, 3), {k: np.round(v * 1000).tolist() for k, v in t.items()}, "com", np.round(com * 1000), "h", round(h, 4))
