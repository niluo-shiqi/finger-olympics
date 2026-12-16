"""
TRAMPOLINE. The bed is a stiff plate on a spring (it moves straight up and down, 600 N/m, slightly lossy).
The video draws it as a stretchy sheet, which is a fake: in the physics it stays flat.

Before every bounce the hand is told what to do in the air: a straight jump, or a front or back somersault (single or double).
It has to land on its fingertips. If the palm touches the bed, the routine is over.
"""
import math

import mujoco
import torch

from env import HandEnv, solid, yawq
from hand import STAND_H

BED_R, K, C = 0.40, 600.0, 1.0
MOVES = {"straight jump": 0, "front somersault": 1, "back somersault": -1, "double front": 2, "double back": -2}
NAMES = list(MOVES)


class Event(HandEnv):
    episode_s = 8.0
    nconmax, njmax = 24, 110
    w_off, w_fall, w_height = 2.0, 30.0, 250.0
    doubles = 0.25               # how often doubles get called

    def equipment(self, spec):
        b = spec.worldbody.add_body(name="bed", pos=[0, 0, 0], gravcomp=1)
        j = b.add_joint(name="bed", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        j.stiffness, j.damping = [K, 0, 0], [C, 0, 0]
        solid(b, "bed", mujoco.mjtGeom.mjGEOM_BOX, 1.0, (0.1, 0.1, 0.15, 1), size=[BED_R, BED_R, 0.01], pos=[0, 0, -0.01], mass=0.12)

    @classmethod
    def model(cls):
        import env as E
        from hand import FINGERS, athlete, touch
        self = cls.__new__(cls)
        spec = athlete(cls.timestep)
        self.equipment(spec)
        for k in FINGERS:
            touch(spec, f"t_{k}", f"{k}_tip_c", mujoco.mjtObj.mjOBJ_BODY, "bed")
        for k in E.BODY_PARTS:
            touch(spec, f"b_{k}", k, mujoco.mjtObj.mjOBJ_BODY, "bed")
        return spec.compile()

    def setup(self):
        n, d = self.n, self.device
        z = lambda: torch.zeros(n, device=d)
        self.T = self.f([MOVES[k] * 2 * math.pi for k in NAMES])
        self.move, self.phi, self.prog, self.air, self.top, self.landed, self.ground = z().long(), z(), z(), z(), z(), z(), z()
        self.bq = int(self.m.jnt_qposadr[self.m.joint("bed").id])
        self.bv = int(self.m.jnt_dofadr[self.m.joint("bed").id])

    def call(self, k):
        p = torch.tensor([1.0, 1.0, 1.0, self.doubles, self.doubles], device=self.device)
        return torch.multinomial(p, k, replacement=True)

    def place(self, mask, k):
        q, v = self.qpos[mask], self.qvel[mask]
        drop = (torch.rand(k, device=self.device) < 0.7) & self.auto
        q[:, 0], q[:, 1] = 0.012 + self.u(k, -0.05, 0.05) * self.auto, 0.036 + self.u(k, -0.05, 0.05) * self.auto
        q[:, 2] = STAND_H + 0.002 + drop * self.u(k, 0.0, 0.6)
        q[:, 3:7] = yawq(self.u(k, -0.1, 0.1))
        self.qpos[mask], self.qvel[mask] = q, v
        self.move[mask] = self.call(k)
        for x in (self.phi, self.prog, self.air, self.landed, self.ground):
            x[mask] = 0.0
        self.top[mask] = 0.0

    def senses(self):
        tgt = self.T[self.move]
        left = tgt - self.phi
        com = self.pos[:, :2] - self.f([0.012, 0.036])
        f = self.axis(0)
        return [torch.stack([com[:, 0] * 4, com[:, 1] * 4, self.pos[:, 2] * 2, f[:, 0], f[:, 1], f[:, 2], tgt / 6, left / 4, torch.sin(left), torch.cos(left),
                             self.qpos[:, self.bq] * 20, self.qvel[:, self.bv] * 0.5, (self.air > 0).float(), self.ground * 4], -1)]

    def score(self):
        tgt = self.T[self.move]
        tips, body = self.tip_touch().sum(-1), self.body_touch().sum(-1)
        up = self.axis(2)[:, 2]
        self.phi = self.phi + self.spin[:, 1] * self.dt
        on = tips + body > 0
        was = self.air
        self.air = torch.where(on, 0.0, self.air + self.dt)
        self.ground = torch.where(on, self.ground + self.dt, 0.0)
        self.top = torch.where(self.air > 0, torch.maximum(self.top, self.pos[:, 2] - STAND_H), self.top)
        land = on & (was > 0.12)
        # somersault progress only pays while flying, and overshooting takes it back
        prog = torch.where(tgt.abs() > 0.1, 1 - (tgt - self.phi).abs() / tgt.abs().clamp(min=0.1), 1 - self.phi.abs() / 3)
        r = 4.0 * (prog - self.prog) * torch.where(tgt.abs() > 0.1, tgt.abs() / 6.28, 0.5)
        self.prog = prog
        off = (self.pos[:, :2] - self.f([0.012, 0.036])).norm(dim=-1)
        err = (tgt - self.phi).abs()
        good = land & (err < 0.6) & (up > 0.75) & (body == 0)
        r = r + good * (6 + self.w_height * self.top.clamp(0, 0.6) + 8 * (tgt.abs() / 6.28)) * torch.exp(-(off / 0.2) ** 2)
        side = self.spin[:, 0] ** 2 + self.spin[:, 2] ** 2
        r = r + 0.03 * self.vel[:, 2].clamp(0, 4) * on - 0.002 * side.clamp(max=300) - self.w_off * off - 0.1 * (self.ground > 0.5) - 0.2 * (1 - self.axis(0)[:, 0]).clamp(0, 1) * (tgt.abs() < 0.1)
        fell = (body > 0) | (off > BED_R - 0.08) | (self.pos[:, 2] < 0.03) | (on & (up < 0.2))
        r = r - self.w_fall * fell
        for i, k in enumerate(NAMES):
            self.count(k, good, (land | (fell & (was > 0))) & (self.move == i))
        self.count("height_cm", self.top * 100, good)
        self.count("lasted", ~fell, fell | (self.steps >= self.max_steps))
        self.result = dict(land=land, good=good, fell=fell, top=self.top.clone(), off=off, move=self.move.clone(), err=err)
        if self.auto:                                        # next move gets called at touchdown
            self.move = torch.where(good, self.call(self.n), self.move)
        self.phi = torch.where(land, torch.atan2(torch.sin(self.phi), torch.cos(self.phi)), self.phi)     # after touchdown only the actual lean is left
        t2 = self.T[self.move]
        p2 = torch.where(t2.abs() > 0.1, 1 - (t2 - self.phi).abs() / t2.abs().clamp(min=0.1), 1 - self.phi.abs() / 3)
        self.prog = torch.where(land, p2, self.prog)
        self.landed += good
        self.top = torch.where(land, 0.0, self.top)
        return r, fell, torch.zeros_like(fell), dict(air=(self.air > 0).float().mean(), off=off.mean())
