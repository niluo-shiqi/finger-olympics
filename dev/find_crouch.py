import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from scipy.optimize import minimize
from hand import *
m = athlete().compile(); d = mujoco.MjData(m)
h = .115
res = {}
def solve(js, f, target, ref):
    best = None
    for _ in range(60):
        x0 = [np.random.uniform(*m.joint(j).range) for j in js]
        def cost(x):
            for j, v in zip(js, x): d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
            mujoco.mj_kinematics(m, d)
            return 1e4 * np.sum((d.site(f + "_tip").xpos - target) ** 2) + .01 * np.sum((np.array(x) - ref) ** 2) + 50*max(0, .022 - d.xpos[m.body(f + "_ds").id][2] - h) ** 2 * 1e3
        r = minimize(cost, x0, bounds=[m.joint(j).range for j in js])
        if best is None or r.fun < best.fun: best = r
    for j, v in zip(js, best.x): d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    print(f, best.fun, dict(zip(js, np.round(best.x, 3).tolist())), np.round(d.site(f + "_tip").xpos * 1000))
d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
for f, y in (("if", .008), ("mf", -.037), ("rf", -.083)):
    solve([f"{f}_{j}" for j in ("mcp", "pip", "dip")], f, np.array([.028, y, -h + .012]), np.array([0., 1.2, .6]))
solve(JOINTS[12:], "th", np.array([-.095, -.035, -h + .012]), np.array([1.8, 0, 1.0, -1.0]))
