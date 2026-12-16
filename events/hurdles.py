"""
THE 3 METRE HURDLES. Five hurdles, 5 cm tall (a third of the hand's standing height), half a metre apart.

Hurdles are hinged at the floor and tip over when hit. Knocking one down is legal, as in real hurdling, but it costs.
The hand has to invent its own way of running. Nobody tells it which finger goes where.
"""
import math

import mujoco
import torch

from env import HandEnv, solid, yawq
from hand import STAND_H, WORLD, HAND

HURDLES = [0.6, 1.1, 1.6, 2.1, 2.6]
FINISH, BAR = 3.1, 0.05


def add_hurdles(spec, xs=HURDLES, y=0.0, tag=""):
    G = mujoco.mjtGeom
    for i, x in enumerate(xs):
        b = spec.worldbody.add_body(name=f"hurdle{tag}{i}", pos=[x, y, 0.001])
        j = b.add_joint(name=f"hurdle{tag}{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], limited=True, range=[-1.5, 1.5])
        j.frictionloss, j.armature, j.damping = 0.002, 2e-5, [5e-5, 0, 0]
        k = dict(density=0)
        solid(b, f"bar{tag}{i}", G.mjGEOM_BOX, 0.4, (0.95, 0.95, 0.95, 1), size=[0.002, 0.125, 0.006], pos=[0, 0, BAR - 0.006], mass=0.008)
        for s in (-1, 1):
            solid(b, f"post{tag}{i}{'ab'[s > 0]}", G.mjGEOM_BOX, 0.4, (0.2, 0.3, 0.8, 1), size=[0.002, 0.003, BAR / 2 - 0.004], pos=[0, 0.12 * s, BAR / 2 - 0.002], mass=0.001)


class Event(HandEnv):
    episode_s = 8.0
    nconmax, njmax = 24, 130
    v_goal = 1.0                 # more speed than this earns nothing extra
    w_knock, w_clear, w_drag, w_fall = 20.0, 30.0, 12.0, 80.0

    def equipment(self, spec):
        solid(spec.worldbody, "floor", mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1], rgba=(0.7, 0.3, 0.25, 1))
        add_hurdles(spec)

    def setup(self):
        self.hx = self.f(HURDLES + [9, 9])
        self.hq = torch.tensor([self.m.jnt_qposadr[self.m.joint(f"hurdle{i}").id] for i in range(5)], device=self.device)
        n, d = self.n, self.device
        self.down = torch.zeros(n, 5, device=d).bool()
        self.over = torch.zeros(n, 5, device=d).bool()
        self.x0 = torch.zeros(n, device=d)
        self.full = torch.zeros(n, device=d).bool()           # started at the start line

        self.tall = torch.linspace(*self.heights, n, device=d)[torch.randperm(n, device=d)]
        b0 = self.m.body("hurdle0").id
        sink = (BAR - self.tall).cpu().numpy()
        def lower(x):                                        # a low hurdle is a full one sunk into the floor
            x[:, :, 2] -= sink[:, None]
            return x
        self.vary("body_pos", slice(b0, b0 + 5), lower)
        self.rerecord()

    heights = (0.004, BAR)       # every world gets its own hurdle height, from speed bump to the real thing

    def place(self, mask, k):
        q = self.qpos[mask]
        full = torch.rand(k, device=self.device) < 0.5 if self.auto else torch.ones(k, device=self.device).bool()
        spots = self.f([0.0, 0.85, 1.35, 1.85, 2.35])[torch.randint(5, (k,), device=self.device)]
        x = torch.where(full, 0.0, spots + self.u(k, -0.06, 0.06))
        q[:, 0], q[:, 1] = x, 0.035 + self.u(k, -0.03, 0.03) * (1 if self.auto else 0)
        q[:, 2] = STAND_H + 0.002
        q[:, 3:7] = yawq(self.u(k, -0.15, 0.15))
        self.qpos[mask] = q
        self.down[mask] = False
        self.full[mask], self.x0[mask] = full, x
        self.over[mask] = x[:, None] - 0.10 > self.hx[None, :5]

    def after_reset(self, mask):
        self.tip0 = torch.where(mask[:, None, None], self.sxpos[:, self.tips], getattr(self, "tip0", self.sxpos[:, self.tips]))

    def senses(self):
        x = self.pos[:, 0]
        nxt = (x[:, None] - 0.09 > self.hx[None]).sum(-1).clamp(max=5)      # a hurdle counts until the thumb is over it
        d1, d2 = self.hx[nxt] - x, self.hx[nxt + 1] - x
        f = self.axis(0)
        ang = torch.cat([self.qpos[:, self.hq], torch.zeros(self.n, 1, device=self.device)], -1).gather(1, nxt[:, None])
        return [torch.stack([(d1 * 5).clamp(-3, 3), (d2 * 5).clamp(-3, 3), (self.pos[:, 1] - 0.035) * 5, f[:, 0], f[:, 1], self.pos[:, 2] * 5, self.tall * 40 - 1], -1), ang,
                self.sxpos[:, self.tips, 2] * 10, (self.hx[nxt][:, None] - self.sxpos[:, self.tips, 0]).clamp(-.5, .5) * 5]

    def score(self):
        f, up = self.axis(0), self.axis(2)[:, 2]
        vx = self.vel[:, 0]
        hit = self.qpos[:, self.hq].abs() > 0.35
        new = (hit & ~self.down).sum(-1)
        self.down = self.down | hit
        over = (self.pos[:, 0][:, None] - 0.10 > self.hx[None, :5])             # hurdles completely behind the hand
        cleared = (over & ~self.over & ~self.down).sum(-1)
        self.over = over
        # pick your feet up: moving a fingertip forwards while it's low costs, and near a hurdle "low" means "lower than the hurdle"
        tip = self.sxpos[:, self.tips]
        v = ((tip[..., 0] - self.tip0[..., 0]) / self.dt).clamp(-3, 3)
        self.tip0 = tip.clone()
        near = (tip[..., 0][..., None] - self.hx[None, None, :5]).abs().amin(-1) < 0.07
        want = torch.where(near, self.tall[:, None] + 0.022, 0.018)
        drag = (v.abs() * (want - (tip[..., 2] - 0.010)).clamp(min=0)).sum(-1)
        touching = self.body_touch()
        r = 3.0 * vx.clamp(-1, self.v_goal) + 0.3 * up - 1.5 * (self.pos[:, 1] - 0.035).abs() - 0.5 * (1 - f[:, 0]) \
            - self.w_knock * new + self.w_clear * cleared - self.w_drag * drag - 0.3 * touching.sum(-1) - 0.002 * self.spin[:, :2].pow(2).sum(-1).clamp(max=200)
        fell = (up < 0.3) | (self.pos[:, 2] < 0.05) | ((self.pos[:, 1] - 0.035).abs() > 0.25)
        done = self.pos[:, 0] > FINISH
        r = r - self.w_fall * fell + 30 * done
        end = (fell | done | (self.steps >= self.max_steps))
        self.result = dict(done=end, ok=done, t=self.steps * self.dt, down=self.down.sum(-1), x=self.pos[:, 0].clone())
        self.count("finish", done, end & self.full)
        self.count("time_s", self.steps * self.dt, done & self.full)
        self.count("knocked", self.down.sum(-1).float(), done & self.full)
        for lo, hi in ((0.0, 0.02), (0.02, 0.035), (0.035, 0.051)):
            self.count(f"knocked@{hi * 100:.0f}cm", self.down.sum(-1).float(), done & self.full & (self.tall >= lo) & (self.tall < hi))
        return r, fell, done, dict(speed=vx.mean(), drag=drag.mean(), fell=fell.float().mean())
