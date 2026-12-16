"""
Thousands of free hands on the GPU (MuJoCo Warp). Events subclass HandEnv and fill in the blanks:

    equipment(spec)          add platform / hurdles / trampoline to the world
    place(mask, k)           where k freshly reset hands start
    senses()                 event-specific observations, a list of [n, ...] tensors
    score()                  -> reward[n], failed[n], finished[n], {name: term} for the log

Shared senses: everything about the hand's own body (perfect, no noise) plus which fingertips touch something.
Actions: 16 joint targets, relative to the standing pose, 50 times a second.
"""
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from hand import FINGERS, HAND, JOINTS, SOLIMP, SOLREF, STAND, STAND_H, TIP, WORLD, athlete, touch

G = 9.81
BODY_PARTS = ["palm_main", "if_bs_c", "mf_bs_c", "rf_bs_c", "if_md_c", "mf_md_c", "rf_md_c", "th_px_c"]


def qrot(q, v):
    """rotate v by quaternion q (wxyz)"""
    u = q[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(u, t, dim=-1)


def qinv(q):
    return q * torch.tensor([1.0, -1, -1, -1], device=q.device)


def qmul(a, b):
    w, x, y, z = a.unbind(-1)
    W, X, Y, Z = b.unbind(-1)
    return torch.stack([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                        w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W], -1)


def yawq(a):
    return torch.stack([torch.cos(a / 2), 0 * a, 0 * a, torch.sin(a / 2)], -1)


class HandEnv:
    substeps, timestep = 10, 0.002       # 50 Hz control
    episode_s = 4.0
    a_scale = 0.9                        # rad per unit of action
    nconmax, njmax = 24, 110

    def equipment(self, spec): pass
    def place(self, mask, k): raise NotImplementedError
    def senses(self): return []
    def score(self): raise NotImplementedError
    def after_reset(self, mask): pass

    @classmethod
    def model(cls):
        """the same world, for plain MuJoCo (videos and tests)"""
        self = cls.__new__(cls)
        spec = athlete(cls.timestep)
        self.equipment(spec)
        sense_touch(spec)
        return spec.compile()

    def __init__(self, n=4096, seed=0, device="cuda"):
        wp.config.quiet = True
        wp.init()
        self.n, self.device, self.dt = n, device, self.substeps * self.timestep
        self.max_steps = int(self.episode_s / self.dt)
        torch.manual_seed(seed)
        self.m = m = self.model()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.mm = mjw.put_model(m)
        self.mm.opt.warn_overflow = 0
        self.dd = mjw.put_data(m, d, nworld=n, nconmax=self.nconmax, njmax=self.njmax)
        with wp.ScopedCapture() as c:
            for _ in range(self.substeps):
                mjw.step(self.mm, self.dd)
        self._step = c.graph
        with wp.ScopedCapture() as c:
            mjw.step(self.mm, self.dd)
        self._one = c.graph
        self.tape = None                     # set to a list to film: gets every 2nd physics step (250 pictures a second)
        with wp.ScopedCapture() as c:
            mjw.kinematics(self.mm, self.dd)
        self._kin = c.graph
        D, t = self.dd, wp.to_torch
        self.qpos, self.qvel, self.ctrl, self.sens = t(D.qpos), t(D.qvel), t(D.ctrl), t(D.sensordata)
        self.warm, self.sxpos, self.gxpos = t(D.qacc_warmstart), t(D.site_xpos), t(D.geom_xpos)
        ids = lambda x: torch.tensor(np.array(x), device=device, dtype=torch.long)
        self.qa = ids([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
        self.va = ids([m.jnt_dofadr[m.joint(j).id] for j in JOINTS])
        self.aid = ids([m.actuator(j + "_act").id for j in JOINTS])
        f = lambda x: torch.tensor(np.array(x), device=device, dtype=torch.float32)
        self.f = f
        self.lo, self.hi = f([m.actuator_ctrlrange[a, 0] for a in self.aid.tolist()]), f([m.actuator_ctrlrange[a, 1] for a in self.aid.tolist()])
        self.stand = f([STAND[j] for j in JOINTS])
        self.tips = ids([m.site(k + "_tip").id for k in FINGERS])
        self.s_tip = ids([m.sensor_adr[m.sensor(f"t_{k}").id] for k in FINGERS])
        self.s_body = ids([m.sensor_adr[m.sensor(f"b_{k}").id] for k in BODY_PARTS])
        self.qpos0 = f(d.qpos)
        self.corners = f([[x, y, z] for x in (-0.1, 0.0) for y in (-0.095, 0.025) for z in (-0.0345, 0.0115)])
        self.na = 16
        self.act = torch.zeros(n, 16, device=device)
        self.prev = torch.zeros(n, 16, device=device)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.tally = {}
        self.auto = True
        self.setup()
        self.reset_idx(torch.ones(n, dtype=torch.bool, device=device))
        self.obs = self.observe()
        self.nobs = self.obs.shape[1]

    def setup(self): pass

    def u(self, k, lo, hi):
        return torch.rand(k, device=self.device) * (hi - lo) + lo

    # ---- handy measurements
    @property
    def pos(self): return self.qpos[:, :3]
    @property
    def quat(self): return self.qpos[:, 3:7]
    @property
    def vel(self): return self.qvel[:, :3]
    @property
    def spin(self): return self.qvel[:, 3:6]                 # in the palm's own frame
    @property
    def q(self): return self.qpos[:, self.qa]
    def axis(self, i):                                       # palm x (finger direction), y (towards the thumb side), z (back of the hand)
        e = torch.zeros(self.n, 3, device=self.device); e[:, i] = 1
        return qrot(self.quat, e)
    def tip_touch(self): return (self.sens[:, self.s_tip] > 0).float()
    def body_touch(self): return (self.sens[:, self.s_body] > 0).float()
    def lowest(self):
        """height of the lowest point of the hand (fingertips or palm corners)"""
        z = self.axis_row_z()
        pc = self.pos[:, 2:3] + (z[:, None] * self.corners[None]).sum(-1)
        return torch.cat([self.sxpos[:, self.tips, 2], pc], -1).min(-1).values
    def axis_row_z(self):
        e = torch.zeros(self.n, 3, device=self.device); e[:, 2] = 1
        return qrot(qinv(self.quat), e)

    def reset_idx(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        q = self.qpos0.repeat(k, 1)
        q[:, self.qa] = self.stand + self.u((k, 16), -0.08, 0.08)
        self.qpos[mask], self.qvel[mask], self.warm[mask], self.sens[mask] = q, 0.0, 0.0, 0.0
        self.steps[mask] = 0
        self.act[mask] = self.prev[mask] = 0.0
        self.place(mask, k)
        self.ctrl[mask] = self.ctrl[mask].index_copy(1, self.aid, self.q[mask])
        wp.capture_launch(self._kin)
        self.after_reset(mask)

    def observe(self):
        up = self.axis_row_z()
        qi = qinv(self.quat)
        own = [up, qrot(qi, self.vel), self.spin * 0.2, self.q - self.stand, self.qvel[:, self.va] * 0.1, self.act, self.tip_touch(), self.body_touch()]
        return torch.nan_to_num(torch.cat(own + self.senses(), -1)).clamp(-20, 20)

    def step(self, a):
        self.prev, self.act = self.act, a.clamp(-3, 3)
        self.ctrl[:, self.aid] = (self.stand + self.a_scale * self.act).clamp(self.lo, self.hi)
        if self.tape is None:
            wp.capture_launch(self._step)
        else:
            for i in range(self.substeps):
                wp.capture_launch(self._one)
                if i % 2:
                    self.tape.append(self.qpos[self.tape_worlds].cpu().numpy().copy())
        wp.capture_launch(self._kin)
        self.steps += 1
        broken = ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1) | (self.qvel.abs().amax(-1) > 300)
        self.qpos[broken], self.qvel[broken] = self.qpos0, 0.0
        r, failed, finished, terms = self.score()
        r = torch.where(broken, 0.0, torch.nan_to_num(r))
        # reward for everyone: move smoothly, don't fry the motors
        smooth = ((self.act - self.prev) ** 2).sum(-1)
        r = r - self.w_smooth * smooth
        timeout = (self.steps >= self.max_steps) & ~failed & ~finished & ~broken
        done = failed | finished | broken | timeout
        self.final_obs = self.observe() if bool(timeout.any()) else None
        if self.auto:
            self.reset_idx(done)
        self.obs = self.observe()
        terms["smooth"], terms["broken"] = smooth.mean(), broken.float().mean()
        return self.obs, r, done, timeout, terms

    w_smooth = 0.004

    def vary(self, name, rows, change):
        """give every world its own version of a model number. change(array [n, rows, ...]) -> array"""
        a = getattr(self.mm, name)
        x = np.repeat(a.numpy()[:1], self.n, 0).copy()
        x[:, rows] = change(x[:, rows])
        setattr(self.mm, name, wp.array(x, dtype=a.dtype, device=a.device))

    def rerecord(self):
        """the simulator is recorded once and replayed; after vary() it has to be recorded again"""
        with wp.ScopedCapture() as c:
            for _ in range(self.substeps):
                mjw.step(self.mm, self.dd)
        self._step = c.graph
        with wp.ScopedCapture() as c:
            mjw.step(self.mm, self.dd)
        self._one = c.graph
        with wp.ScopedCapture() as c:
            mjw.kinematics(self.mm, self.dd)
        self._kin = c.graph

    def count(self, name, ok, mask):
        """keep score for the log: average of ok over mask"""
        s = self.tally.setdefault(name, torch.zeros(2, device=self.device))
        s += torch.stack([(ok.float() * mask.float()).sum(), mask.float().sum()])

    def pop_tally(self):
        out = {k: (v[0] / v[1]).item() if v[1] > 0 else float("nan") for k, v in self.tally.items()}
        self.tally = {}
        return out


def sense_touch(spec):
    for k in FINGERS:
        touch(spec, f"t_{k}", f"{k}_tip_c", mujoco.mjtObj.mjOBJ_BODY, "world")
    for k in BODY_PARTS:
        touch(spec, f"b_{k}", k, mujoco.mjtObj.mjOBJ_BODY, "world")


def solid(body, name, type_, friction=1.0, rgba=(0.8, 0.8, 0.85, 1), **k):
    g = body.add_geom(name=name, type=type_, contype=WORLD, conaffinity=HAND, rgba=list(rgba), **k)
    g.friction, g.solref, g.solimp = [friction, 0.005, 0.0001], SOLREF, SOLIMP
    return g
