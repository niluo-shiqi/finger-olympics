"""Who carries the barbell? Joint angles vs their limits, motor torques, and self-contact while holding."""
import sys; sys.path.insert(0, ".")
import torch, numpy as np, mujoco, warp as wp
from record import rollout, first_done
from hand import JOINTS
import events.lift as E
for kg in (2., 12., 19.):
    E.Event.weights = lambda self: torch.full((self.n,), kg, device=self.device)
    T = []
    env, tape, res = rollout("lift", "runs/lift4/last.pt", 64, 3.5, each=lambda e, s: T.append(wp.to_torch(e.dd.actuator_force)[:, e.aid].cpu().numpy().copy()))
    when, R = first_done(res); k = int(np.where(R["ok"])[0][0]); s = int(when[k]) - 10
    q = tape[s * 5, k]; m = E.Event.model(); d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d)
    print(f"--- {kg} kg, max |motor torque| ever {np.abs(np.stack(T)).max():.3f} N m")
    for i, j in enumerate(JOINTS):
        lo, hi = m.joint(j).range; a = q[m.jnt_qposadr[m.joint(j).id]]
        print(f"{j:7s} angle {a:6.2f}  range {lo:5.2f}..{hi:4.2f} {'AT LIMIT' if a < lo + .02 or a > hi - .02 else ''}  torque {np.stack(T)[s-5:s+5, k, i].mean():5.2f}")
    print("contacts", sorted({tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name))) for c in d.contact[:d.ncon]}), "deepest mm", round(1000 * min(c.dist for c in d.contact[:d.ncon]), 2))
